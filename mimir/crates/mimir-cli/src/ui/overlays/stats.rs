use chrono::Datelike;

use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::{Constraint, Layout, Rect},
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::{StatsOverlay, StatsPeriod, StatsTab};

use super::super::{
    layout::centered_rect,
    text::{cache_hit_percent, width::truncate_to_width_with_ellipsis},
    theme::{accent_color, blend_color, modal_bg, muted_color, subtle_color, text_color},
};
use super::shell::{render_dialog_header, render_modal_frame};

const DIALOG_WIDTH: u16 = 96;
const DIALOG_HEIGHT: u16 = 26;

pub(super) fn render(stats: &StatsOverlay, area: Rect, buf: &mut Buffer) {
    let modal = centered_rect(area, DIALOG_WIDTH, DIALOG_HEIGHT);
    let inner = render_modal_frame(modal, buf);
    let content = Rect::new(
        inner.x.saturating_add(1),
        inner.y,
        inner.width.saturating_sub(2),
        inner.height,
    );
    let [header, navigation, divider, body, footer] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Min(1),
        Constraint::Length(1),
    ])
    .areas(content);

    render_dialog_header("Usage statistics · all sessions", header, buf);
    Paragraph::new(navigation_line(stats, navigation.width))
        .style(Style::default().bg(modal_bg()))
        .render(navigation, buf);
    Paragraph::new(Span::styled(
        "─".repeat(usize::from(divider.width)),
        Style::default().fg(muted_color()).bg(modal_bg()),
    ))
    .render(divider, buf);

    if let Some(error) = &stats.error {
        Paragraph::new(Line::from(vec![
            Span::styled(
                "Could not load usage: ",
                Style::default().fg(accent_color()),
            ),
            Span::styled(error.clone(), Style::default().fg(text_color())),
        ]))
        .style(Style::default().bg(modal_bg()))
        .render(body, buf);
    } else if let Some(snapshot) = &stats.snapshot {
        match stats.tab {
            StatsTab::Overview => render_overview(snapshot, stats.period, body, buf),
            StatsTab::Models => render_models(stats, body, buf),
        }
    } else {
        Paragraph::new(Span::styled(
            "Loading usage…",
            Style::default().fg(subtle_color()).bg(modal_bg()),
        ))
        .render(body, buf);
    }

    Paragraph::new(footer_line(footer.width))
        .style(Style::default().fg(subtle_color()).bg(modal_bg()))
        .render(footer, buf);
}

fn navigation_line(stats: &StatsOverlay, width: u16) -> Line<'static> {
    let available = usize::from(width);
    let (overview, models, period_labels) = if available >= 56 {
        (
            " Overview ",
            " Models ",
            ["All time", "Today", "This week", "This month"],
        )
    } else if available >= 41 {
        (" Overview ", " Models ", ["All", "Today", "Week", "Month"])
    } else {
        ("Overview", "Models", ["A", "D", "W", "M"])
    };
    let tabs_width = usize::from(overview.cell_width()) + 1 + usize::from(models.cell_width());
    let periods_width = period_labels
        .iter()
        .map(|label| usize::from(label.cell_width()))
        .sum::<usize>()
        + period_labels.len().saturating_sub(1);
    let gap = available.saturating_sub(tabs_width + periods_width);
    let mut spans = vec![
        tab_span(overview, stats.tab == StatsTab::Overview),
        Span::raw(" "),
        tab_span(models, stats.tab == StatsTab::Models),
        Span::raw(" ".repeat(gap)),
    ];
    for (index, (period, label)) in StatsPeriod::ALL.into_iter().zip(period_labels).enumerate() {
        if index > 0 {
            spans.push(Span::raw(" "));
        }
        spans.push(tab_span(label, period == stats.period));
    }
    Line::from(spans)
}

fn tab_span(label: &'static str, selected: bool) -> Span<'static> {
    let style = if selected {
        Style::default()
            .fg(modal_bg())
            .bg(accent_color())
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(muted_color()).bg(modal_bg())
    };
    Span::styled(label, style)
}

fn footer_line(width: u16) -> Line<'static> {
    const GROUPS: [&str; 4] = [
        "tab / ← →  pages",
        "r / 1–4  range",
        "↑ / ↓  models",
        "esc close",
    ];
    let content_width = GROUPS
        .iter()
        .map(|group| group.chars().count())
        .sum::<usize>();
    let available = usize::from(width);
    if available < content_width + GROUPS.len() {
        const COMPACT: &str = "tab pages · r range · ↑/↓ models · esc close";
        if usize::from(COMPACT.cell_width()) <= available {
            return Line::from(COMPACT);
        }
        return Line::from(truncate_to_width_with_ellipsis(
            "tab · r · ↑↓ · esc",
            available,
        ));
    }

    let whitespace = available - content_width;
    let gaps = GROUPS.len() - 1;
    let gap_width = whitespace / gaps;
    let extra = whitespace % gaps;
    let mut text = String::with_capacity(available);
    for (index, group) in GROUPS.into_iter().enumerate() {
        text.push_str(group);
        if index < gaps {
            text.push_str(&" ".repeat(gap_width + usize::from(index < extra)));
        }
    }
    Line::from(text)
}

fn render_overview(
    snapshot: &mimir_memory::UsageSnapshot,
    selected: StatsPeriod,
    area: Rect,
    buf: &mut Buffer,
) {
    if area.width < 58 || area.height < 16 || snapshot.activity.is_empty() {
        render_compact_overview(snapshot, selected, area, buf);
        return;
    }

    let [heatmap, legend, _, favorite, stats] = Layout::vertical([
        Constraint::Length(8),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Length(5),
    ])
    .areas(area);
    Paragraph::new(activity_heatmap_lines(&snapshot.activity, heatmap.width))
        .style(Style::default().bg(modal_bg()))
        .render(heatmap, buf);
    Paragraph::new(heatmap_legend_line())
        .style(Style::default().bg(modal_bg()))
        .render(legend, buf);

    let favorite_name = favorite_model(snapshot, selected).unwrap_or_else(|| "n/a".to_string());
    Paragraph::new(Line::from(vec![
        Span::styled(
            "Favorite model: ",
            Style::default().fg(muted_color()).bg(modal_bg()),
        ),
        Span::styled(
            favorite_name,
            Style::default()
                .fg(accent_color())
                .bg(modal_bg())
                .add_modifier(Modifier::BOLD),
        ),
    ]))
    .render(favorite, buf);

    let totals = selected.totals(&snapshot.overview);
    let total_tokens = total_tokens(totals);
    let [left, _, right] = Layout::horizontal([
        Constraint::Fill(1),
        Constraint::Length(4),
        Constraint::Fill(1),
    ])
    .areas(stats);
    let left_lines = vec![
        metric_row("Total tokens", total_tokens, left.width),
        metric_row("Input (total)", totals.input_tokens, left.width),
        metric_row("Output", totals.output_tokens, left.width),
        metric_row("Cache read", totals.cache_read_tokens, left.width),
        metric_row("Cache write", totals.cache_write_tokens, left.width),
    ];
    let right_lines = vec![
        metric_row("Reasoning", totals.reasoning_tokens, right.width),
        metric_text_row("Sessions", totals.sessions.to_string(), right.width),
        metric_text_row("Requests", totals.requests.to_string(), right.width),
        metric_text_row("Active days", totals.active_days.to_string(), right.width),
        metric_text_row(
            "Cache hit",
            cache_hit_percent(totals.cache_read_tokens, totals.input_tokens)
                .unwrap_or_else(|| "—".to_string()),
            right.width,
        ),
    ];
    Paragraph::new(left_lines)
        .style(Style::default().bg(modal_bg()))
        .render(left, buf);
    Paragraph::new(right_lines)
        .style(Style::default().bg(modal_bg()))
        .render(right, buf);
}

fn render_compact_overview(
    snapshot: &mimir_memory::UsageSnapshot,
    selected: StatsPeriod,
    area: Rect,
    buf: &mut Buffer,
) {
    let totals = selected.totals(&snapshot.overview);
    let lines = vec![
        Line::from(vec![
            metric("Tokens", format_tokens(total_tokens(totals))),
            Span::raw("    "),
            metric("Requests", totals.requests.to_string()),
            Span::raw("    "),
            metric("Sessions", totals.sessions.to_string()),
            Span::raw("    "),
            metric(
                "Cache hit",
                cache_hit_percent(totals.cache_read_tokens, totals.input_tokens)
                    .unwrap_or_else(|| "—".to_string()),
            ),
        ]),
        Line::default(),
        heading("Token breakdown"),
        metric_row("Input (total)", totals.input_tokens, area.width),
        metric_row("Output", totals.output_tokens, area.width),
        metric_row("Reasoning", totals.reasoning_tokens, area.width),
        metric_row("Cache read", totals.cache_read_tokens, area.width),
        metric_row("Cache write", totals.cache_write_tokens, area.width),
    ];
    Paragraph::new(lines)
        .style(Style::default().fg(text_color()).bg(modal_bg()))
        .render(area, buf);
}

fn activity_heatmap_lines(activity: &[mimir_memory::DailyUsage], width: u16) -> Vec<Line<'static>> {
    const LABEL_WIDTH: usize = 4;
    let Some((first, last)) = activity.first().zip(activity.last()) else {
        return Vec::new();
    };
    let leading = first.date.weekday().num_days_from_monday() as usize;
    let trailing = 6 - last.date.weekday().num_days_from_monday() as usize;
    let weeks = (leading + activity.len() + trailing) / 7;
    let grid_width = usize::from(width).saturating_sub(LABEL_WIDTH);
    if weeks == 0 || grid_width < weeks {
        return Vec::new();
    }
    let week_start = |week: usize| week.saturating_mul(grid_width) / weeks;
    let week_width = |week: usize| week_start(week + 1).saturating_sub(week_start(week));
    let max_tokens = activity
        .iter()
        .map(|day| day.tokens)
        .max()
        .unwrap_or_default();

    let mut header = vec![' '; LABEL_WIDTH + grid_width];
    let mut next_free = LABEL_WIDTH;
    for (index, day) in activity
        .iter()
        .enumerate()
        .filter(|(_, day)| day.date.day() == 1)
    {
        let week = (leading + index) / 7;
        let start = LABEL_WIDTH + week_start(week);
        if start < next_free || start >= header.len() {
            continue;
        }
        let label = day.date.format("%b").to_string();
        for (offset, character) in label.chars().enumerate() {
            let column = start + offset;
            if column >= header.len() {
                break;
            }
            header[column] = character;
        }
        next_free = start + label.len() + 1;
    }

    let mut lines = vec![Line::from(Span::styled(
        header.into_iter().collect::<String>(),
        Style::default().fg(muted_color()).bg(modal_bg()),
    ))];
    for weekday in 0..7 {
        let label = match weekday {
            0 => "Mon ",
            2 => "Wed ",
            4 => "Fri ",
            6 => "Sun ",
            _ => "    ",
        };
        let mut spans = vec![Span::styled(
            label,
            Style::default().fg(muted_color()).bg(modal_bg()),
        )];
        for week in 0..weeks {
            let cell_width = week_width(week);
            let grid_index = week * 7 + weekday;
            if grid_index < leading || grid_index - leading >= activity.len() {
                spans.push(Span::raw(" ".repeat(cell_width)));
                continue;
            }
            let day = &activity[grid_index - leading];
            spans.push(heatmap_cell(day.tokens, max_tokens, cell_width));
        }
        lines.push(Line::from(spans));
    }
    lines
}

fn heatmap_cell(tokens: u64, max_tokens: u64, width: usize) -> Span<'static> {
    let (symbol, color) = if tokens == 0 || max_tokens == 0 {
        ('·', subtle_color())
    } else {
        let quartile = (u128::from(tokens) * 4 - 1) / u128::from(max_tokens);
        let intensity = match quartile {
            0 => 64,
            1 => 128,
            2 => 192,
            _ => 255,
        };
        ('█', blend_color(modal_bg(), accent_color(), intensity))
    };
    Span::styled(
        symbol.to_string().repeat(width),
        Style::default().fg(color).bg(modal_bg()),
    )
}

fn heatmap_legend_line() -> Line<'static> {
    Line::from(vec![
        Span::styled(
            "    Less ",
            Style::default().fg(muted_color()).bg(modal_bg()),
        ),
        heatmap_cell(0, 4, 1),
        Span::raw(" "),
        heatmap_cell(1, 4, 1),
        Span::raw(" "),
        heatmap_cell(2, 4, 1),
        Span::raw(" "),
        heatmap_cell(3, 4, 1),
        Span::raw(" "),
        heatmap_cell(4, 4, 1),
        Span::styled(" More", Style::default().fg(muted_color()).bg(modal_bg())),
    ])
}

fn favorite_model(snapshot: &mimir_memory::UsageSnapshot, selected: StatsPeriod) -> Option<String> {
    snapshot
        .models
        .iter()
        .filter(|model| selected.totals(&model.periods).requests > 0)
        .max_by_key(|model| total_tokens(selected.totals(&model.periods)))
        .map(|model| format!("{}/{}", model.provider, model.model))
}

fn total_tokens(totals: &mimir_memory::UsageTotals) -> u64 {
    totals
        .input_tokens
        .saturating_add(totals.output_tokens)
        .saturating_add(totals.reasoning_tokens)
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the display helper accepts freshly formatted owned values from its callers"
)]
fn metric(label: &'static str, value: String) -> Span<'static> {
    Span::styled(
        format!("{label} {value}"),
        Style::default()
            .fg(text_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
    )
}

fn heading(label: &'static str) -> Line<'static> {
    Line::from(Span::styled(
        label,
        Style::default()
            .fg(accent_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
    ))
}

fn metric_row(label: &str, value: u64, width: u16) -> Line<'static> {
    metric_text_row(label, format_tokens(value), width)
}

fn metric_text_row(label: &str, value: String, width: u16) -> Line<'static> {
    let spacing = usize::from(width)
        .saturating_sub(label.chars().count() + value.chars().count())
        .max(1);
    Line::from(vec![
        Span::styled(
            label.to_string(),
            Style::default().fg(muted_color()).bg(modal_bg()),
        ),
        Span::raw(" ".repeat(spacing)),
        Span::styled(
            value,
            Style::default()
                .fg(text_color())
                .bg(modal_bg())
                .add_modifier(Modifier::BOLD),
        ),
    ])
}

fn render_models(stats: &StatsOverlay, area: Rect, buf: &mut Buffer) {
    let Some(snapshot) = &stats.snapshot else {
        return;
    };

    let mut models = snapshot
        .models
        .iter()
        .filter(|model| stats.period.totals(&model.periods).requests > 0)
        .collect::<Vec<_>>();
    models.sort_by_key(|model| {
        let totals = stats.period.totals(&model.periods);
        std::cmp::Reverse(
            totals
                .input_tokens
                .saturating_add(totals.output_tokens)
                .saturating_add(totals.reasoning_tokens),
        )
    });
    if models.is_empty() {
        Paragraph::new(Span::styled(
            format!("No model requests recorded for {}.", stats.period.label()),
            Style::default().fg(subtle_color()).bg(modal_bg()),
        ))
        .render(area, buf);
        return;
    }
    let compact = area.width < 64;
    let mut lines = vec![model_header(area.width, compact)];
    let rows_per_model = if compact { 2 } else { 1 };
    let visible = (usize::from(area.height.saturating_sub(1)) / rows_per_model).max(1);
    let selected = stats.model_index.min(models.len().saturating_sub(1));
    let start = selected.saturating_sub(visible.saturating_sub(1));
    for model in models.into_iter().skip(start).take(visible) {
        let totals = stats.period.totals(&model.periods);
        let total = totals
            .input_tokens
            .saturating_add(totals.output_tokens)
            .saturating_add(totals.reasoning_tokens);
        let name = format!("{}/{}", model.provider, model.model);
        let style = Style::default().fg(text_color()).bg(modal_bg());
        if compact {
            lines.push(Line::from(Span::styled(
                truncate_to_width_with_ellipsis(&name, usize::from(area.width)),
                style.add_modifier(Modifier::BOLD),
            )));
            lines.push(Line::from(Span::styled(
                format!(
                    "{} tokens · {} hit · {} req",
                    format_tokens(total),
                    cache_hit_percent(totals.cache_read_tokens, totals.input_tokens)
                        .unwrap_or_else(|| "—".to_string()),
                    totals.requests,
                ),
                style,
            )));
        } else {
            lines.push(Line::from(Span::styled(
                model_columns(
                    &name,
                    &format_tokens(total),
                    &format_tokens(totals.input_tokens),
                    &format_tokens(totals.output_tokens),
                    &cache_hit_percent(totals.cache_read_tokens, totals.input_tokens)
                        .unwrap_or_else(|| "—".to_string()),
                    &totals.requests.to_string(),
                    area.width,
                ),
                style,
            )));
        }
    }
    Paragraph::new(lines)
        .style(Style::default().bg(modal_bg()))
        .render(area, buf);
}

fn model_header(width: u16, compact: bool) -> Line<'static> {
    let text = if compact {
        "Model usage".to_string()
    } else {
        model_columns(
            "Model",
            "Tokens",
            "Input",
            "Output",
            "Cache hit",
            "Requests",
            width,
        )
    };
    Line::from(Span::styled(
        text,
        Style::default()
            .fg(muted_color())
            .bg(modal_bg())
            .add_modifier(Modifier::BOLD),
    ))
}

fn model_columns(
    name: &str,
    total: &str,
    input: &str,
    output: &str,
    cache_hit: &str,
    requests: &str,
    width: u16,
) -> String {
    const VALUE_WIDTH: usize = 10;
    let name_width = usize::from(width).saturating_sub(VALUE_WIDTH * 5);
    let name = truncate_to_width_with_ellipsis(name, name_width);
    let name_padding = name_width.saturating_sub(usize::from(name.cell_width()));
    format!(
        "{name}{}{total:>VALUE_WIDTH$}{input:>VALUE_WIDTH$}{output:>VALUE_WIDTH$}{cache_hit:>VALUE_WIDTH$}{requests:>VALUE_WIDTH$}",
        " ".repeat(name_padding),
    )
}

#[expect(
    clippy::cast_precision_loss,
    reason = "abbreviated display intentionally rounds token totals to one decimal place"
)]
fn format_tokens(value: u64) -> String {
    if value >= 1_000_000_000 {
        format!("{:.1}b", value as f64 / 1_000_000_000.0)
    } else if value >= 1_000_000 {
        format!("{:.1}m", value as f64 / 1_000_000.0)
    } else if value >= 1_000 {
        format!("{:.1}k", value as f64 / 1_000.0)
    } else {
        value.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_memory::{ModelUsage, UsagePeriods, UsageSnapshot, UsageTotals};

    fn buffer_text(buffer: &Buffer) -> String {
        buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    #[test]
    fn stats_overlay_renders_overview_and_models_without_clipping_core_controls() {
        let snapshot = UsageSnapshot {
            overview: UsagePeriods {
                overall: UsageTotals {
                    input_tokens: 1_200,
                    output_tokens: 300,
                    reasoning_tokens: 100,
                    cache_read_tokens: 900,
                    requests: 4,
                    sessions: 2,
                    ..UsageTotals::default()
                },
                day: UsageTotals {
                    requests: 1,
                    ..UsageTotals::default()
                },
                ..UsagePeriods::default()
            },
            models: vec![ModelUsage {
                provider: "chatgpt".to_string(),
                model: "gpt-5.6-sol".to_string(),
                periods: UsagePeriods {
                    overall: UsageTotals {
                        input_tokens: 1_200,
                        output_tokens: 300,
                        cache_read_tokens: 900,
                        requests: 4,
                        ..UsageTotals::default()
                    },
                    ..UsagePeriods::default()
                },
            }],
            activity: Vec::new(),
        };
        let mut stats = StatsOverlay::loaded(snapshot);
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);
        render(&stats, area, &mut buffer);
        let overview = buffer_text(&buffer);
        assert!(overview.contains("Usage statistics"));
        assert!(overview.contains("Token breakdown"));

        assert!(overview.contains("Cache write"));
        assert!(overview.contains("Input (total)"));
        assert!(overview.contains("75%"));
        assert!(overview.contains("This month"));
        assert!(overview.contains("esc close"));

        stats.select_next_tab();
        let mut buffer = Buffer::empty(area);
        render(&stats, area, &mut buffer);
        let models = buffer_text(&buffer);
        assert!(models.contains("chatgpt/gpt-5.6-sol"));
        assert!(models.contains("Requests"));
        assert!(models.contains("Cache hit"));

        assert!(models.contains('4'));

        let narrow = Rect::new(0, 0, 40, 24);
        let mut buffer = Buffer::empty(narrow);
        render(&stats, narrow, &mut buffer);
        assert!(buffer_text(&buffer).contains("1.5k tokens · 75% hit · 4 req"));

        stats.select_period(StatsPeriod::Day);
        let mut buffer = Buffer::empty(area);
        render(&stats, area, &mut buffer);
        assert!(buffer_text(&buffer).contains("No model requests recorded for Today."));
    }

    #[test]
    fn responsive_rows_fit_cell_width_and_preserve_selected_styles() {
        let stats = StatsOverlay::loaded(UsageSnapshot::default());
        let line_width = |line: &Line<'_>| {
            line.spans
                .iter()
                .map(|span| usize::from(span.content.as_ref().cell_width()))
                .sum::<usize>()
        };

        for width in [22, 30, 42, 54, 92] {
            let navigation = navigation_line(&stats, width);
            assert!(line_width(&navigation) <= usize::from(width));
        }
        for width in [12, 24, 42, 92] {
            let footer = footer_line(width);
            assert!(line_width(&footer) <= usize::from(width));
        }

        let navigation = navigation_line(&stats, 92);
        assert_eq!(navigation.spans[0].style.bg, Some(accent_color()));
        let metric = metric_text_row("Sessions", "42".to_string(), 20);
        assert_eq!(metric.spans[0].style.fg, Some(muted_color()));
        assert_eq!(metric.spans[2].style.fg, Some(text_color()));

        let model = model_columns("供应商/模型🚀", "123", "100", "20", "95%", "3", 64);
        assert_eq!(usize::from(model.cell_width()), 64);
    }
}
