mod calendar;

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
    tabs,
    text::{cache_hit_percent, width::truncate_to_width_with_ellipsis},
    theme::{accent_color, modal_bg, muted_color, subtle_color, text_color},
};
use super::shell::{key_hints, render_dialog_header, render_modal_frame};

fn cache_hit_label(cache: mimir_memory::CacheTotals) -> String {
    if cache.requests == 0 {
        return "—".to_string();
    }
    if cache.cache_read_reported_requests == 0 {
        return "Unknown".to_string();
    }
    let percent = cache_hit_percent(cache.cache_read_tokens, cache.cache_reported_input_tokens)
        .unwrap_or_else(|| "—".to_string());
    if cache.cache_read_reported_requests < cache.requests {
        format!("{percent}*")
    } else {
        percent
    }
}

/// Input not read from cache per conversation turn, averaged over the turns
/// that reported cache telemetry: the per-request cost the ratio hides.
fn uncached_per_turn_label(cache: mimir_memory::CacheTotals) -> String {
    if cache.requests > 0 && cache.cache_read_reported_requests == 0 {
        return "Unknown".to_string();
    }
    cache
        .cache_reported_input_tokens
        .checked_sub(cache.cache_read_tokens)
        .and_then(|uncached| uncached.checked_div(cache.cache_read_reported_requests))
        .map_or_else(|| "—".to_string(), format_tokens)
}

fn uncached_input_label(totals: &mimir_memory::UsageTotals) -> String {
    if totals.cache_read_reported_requests < totals.requests {
        return "Unknown".to_string();
    }
    totals
        .input_tokens
        .checked_sub(totals.cache_read_tokens)
        .and_then(|remaining| remaining.checked_sub(totals.cache_write_tokens))
        .map_or_else(|| "—".to_string(), format_tokens)
}

fn cache_read_label(totals: &mimir_memory::UsageTotals) -> String {
    if totals.requests > 0 && totals.cache_read_reported_requests == 0 {
        return "Unknown".to_string();
    }
    let tokens = format_tokens(totals.cache_read_tokens);
    if totals.cache_read_reported_requests < totals.requests {
        format!("{tokens}*")
    } else {
        tokens
    }
}

fn cache_coverage_note(totals: &mimir_memory::UsageTotals, width: u16) -> Line<'static> {
    let note = if totals.requests == 0 {
        String::new()
    } else if totals.cache_read_reported_requests == 0 {
        "Cache telemetry unavailable from these requests.".to_string()
    } else if totals.cache_read_reported_requests < totals.requests {
        if width < 56 {
            format!(
                "* {}/{} requests; reported-input %",
                totals.cache_read_reported_requests, totals.requests
            )
        } else {
            format!(
                "* Cache: {}/{} requests reported; % uses reported input.",
                totals.cache_read_reported_requests, totals.requests
            )
        }
    } else if width < 88 {
        "Cache hit = cached / input of conversation turns.".to_string()
    } else {
        "Cache hit = cached / input of conversation turns; aux = compaction, summaries, routing."
            .to_string()
    };
    Line::from(Span::styled(
        truncate_to_width_with_ellipsis(&note, usize::from(width)),
        Style::default().fg(subtle_color()),
    ))
}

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

    Paragraph::new(footer_line(footer.width)).render(footer, buf);
}

fn navigation_line(stats: &StatsOverlay, width: u16) -> Line<'static> {
    const PAGES: [&str; 2] = ["Overview", "Models"];
    const PERIODS: [[&str; 4]; 3] = [
        ["All time", "Session", "This week", "This month"],
        ["All", "Session", "Week", "Month"],
        ["A", "D", "W", "M"],
    ];
    // Padded labels one column apart, as the tab strip lays them out.
    let natural = |labels: &[&str]| {
        labels
            .iter()
            .map(|label| usize::from(label.cell_width()) + 3)
            .sum::<usize>()
            .saturating_sub(1)
    };
    let available = usize::from(width);
    let periods = PERIODS
        .iter()
        .find(|periods| natural(&PAGES) + 1 + natural(periods.as_slice()) <= available)
        .unwrap_or(&PERIODS[2]);
    // When even the shortest periods leave too little room, the page tabs
    // scroll instead, so every period stays visible.
    let periods_width = u16::try_from(natural(periods))
        .unwrap_or(u16::MAX)
        .min(width);
    let pages_width = u16::try_from(natural(&PAGES))
        .unwrap_or(u16::MAX)
        .min(width.saturating_sub(periods_width + 1));
    let page = usize::from(stats.tab == StatsTab::Models);
    let period = StatsPeriod::ALL
        .iter()
        .position(|period| *period == stats.period)
        .unwrap_or(0);
    let mut spans = tabs::line(&tabs::strip(PAGES, page, pages_width)).spans;
    spans.push(Span::raw(" ".repeat(usize::from(
        width.saturating_sub(pages_width + periods_width),
    ))));
    spans.extend(tabs::line(&tabs::strip(*periods, period, periods_width)).spans);
    Line::from(spans)
}

fn footer_line(width: u16) -> Line<'static> {
    const GROUPS: [(&str, &str); 4] = [
        ("tab / ← →", "  pages"),
        ("r / 1–4", "  range"),
        ("↑ / ↓", "  models"),
        ("esc", " close"),
    ];
    let base = Style::default().bg(modal_bg());
    let content_width = GROUPS
        .iter()
        .map(|(key, label)| key.chars().count() + label.chars().count())
        .sum::<usize>();
    let available = usize::from(width);
    if available < content_width + GROUPS.len() {
        const COMPACT: &str = "tab pages · r range · ↑/↓ models · esc close";
        if usize::from(COMPACT.cell_width()) <= available {
            return key_hints(COMPACT, base);
        }
        return key_hints(
            &truncate_to_width_with_ellipsis("tab · r · ↑↓ · esc", available),
            base,
        );
    }

    let whitespace = available - content_width;
    let gaps = GROUPS.len() - 1;
    let gap_width = whitespace / gaps;
    let extra = whitespace % gaps;
    let mut spans = Vec::with_capacity(GROUPS.len() * 3);
    for (index, (key, label)) in GROUPS.into_iter().enumerate() {
        spans.push(Span::styled(key, base.fg(accent_color())));
        spans.push(Span::styled(label, base.fg(subtle_color())));
        if index < gaps {
            spans.push(Span::styled(
                " ".repeat(gap_width + usize::from(index < extra)),
                base,
            ));
        }
    }
    Line::from(spans)
}

fn render_overview(
    snapshot: &mimir_memory::UsageSnapshot,
    selected: StatsPeriod,
    area: Rect,
    buf: &mut Buffer,
) {
    let activity = if selected == StatsPeriod::Session {
        &snapshot.session_activity
    } else {
        &snapshot.activity
    };
    if area.width < 24 || area.height < 19 || activity.is_empty() {
        render_compact_overview(snapshot, selected, area, buf);
        return;
    }

    let [label, heatmap, favorite, stats, coverage] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(9),
        Constraint::Length(2),
        Constraint::Length(6),
        Constraint::Length(1),
    ])
    .areas(area);
    Paragraph::new(Span::styled(
        if selected == StatsPeriod::Session {
            "Recent activity · daily tokens · current session"
        } else {
            "Recent activity · daily tokens · all sessions"
        },
        Style::default().fg(muted_color()).bg(modal_bg()),
    ))
    .render(label, buf);
    Paragraph::new(activity_heatmap_lines(activity, heatmap.width))
        .style(Style::default().bg(modal_bg()))
        .render(heatmap, buf);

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
    Paragraph::new(cache_coverage_note(totals, coverage.width)).render(coverage, buf);
    let total_tokens = total_tokens(totals);
    let [left, _, right] = Layout::horizontal([
        Constraint::Fill(1),
        Constraint::Length(4),
        Constraint::Fill(1),
    ])
    .areas(stats);
    let left_lines = vec![
        metric_row("Total tokens", total_tokens, left.width),
        metric_text_row("Input (uncached)", uncached_input_label(totals), left.width),
        metric_row("Output", totals.output_tokens, left.width),
        metric_text_row("Cache read", cache_read_label(totals), left.width),
        metric_row("Cache write", totals.cache_write_tokens, left.width),
        metric_text_row(
            "Uncached / turn",
            uncached_per_turn_label(totals.conversation),
            left.width,
        ),
    ];
    let right_lines = vec![
        metric_row("Reasoning", totals.reasoning_tokens, right.width),
        metric_text_row("Sessions", totals.sessions.to_string(), right.width),
        metric_text_row("Requests", totals.requests.to_string(), right.width),
        metric_text_row("Active days", totals.active_days.to_string(), right.width),
        metric_text_row(
            "Cache hit",
            cache_hit_label(totals.conversation),
            right.width,
        ),
        metric_text_row(
            "Aux cache hit",
            cache_hit_label(totals.auxiliary()),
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
        ]),
        metric_text_row(
            "Cache hit",
            cache_hit_label(totals.conversation),
            area.width,
        ),
        metric_text_row(
            "Uncached / turn",
            uncached_per_turn_label(totals.conversation),
            area.width,
        ),
        metric_text_row(
            "Aux cache hit",
            cache_hit_label(totals.auxiliary()),
            area.width,
        ),
        cache_coverage_note(totals, area.width),
        heading("Token breakdown"),
        metric_text_row("Input (uncached)", uncached_input_label(totals), area.width),
        metric_row("Output", totals.output_tokens, area.width),
        metric_row("Reasoning", totals.reasoning_tokens, area.width),
        metric_text_row("Cache read", cache_read_label(totals), area.width),
        metric_row("Cache write", totals.cache_write_tokens, area.width),
    ];
    Paragraph::new(lines)
        .style(Style::default().fg(text_color()).bg(modal_bg()))
        .render(area, buf);
}

fn activity_heatmap_lines(activity: &[mimir_memory::DailyUsage], width: u16) -> Vec<Line<'static>> {
    let days = activity
        .iter()
        .map(|day| (day.date, day.tokens))
        .collect::<Vec<_>>();
    calendar::activity_calendar(&days, width)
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

    let [area, coverage] =
        Layout::vertical([Constraint::Min(1), Constraint::Length(1)]).areas(area);
    Paragraph::new(cache_coverage_note(
        stats.period.totals(&snapshot.overview),
        coverage.width,
    ))
    .render(coverage, buf);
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
                    cache_hit_label(totals.conversation),
                    totals.requests,
                ),
                style,
            )));
        } else {
            lines.push(Line::from(Span::styled(
                model_columns(
                    &name,
                    &format_tokens(total),
                    &uncached_input_label(totals),
                    &format_tokens(totals.output_tokens),
                    &cache_hit_label(totals.conversation),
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
            "Uncached",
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
    use crate::ui::theme::highlight_bg;
    use mimir_memory::{CacheTotals, ModelUsage, UsagePeriods, UsageSnapshot, UsageTotals};

    fn buffer_text(buffer: &Buffer) -> String {
        buffer
            .content
            .iter()
            .map(ratatui::buffer::Cell::symbol)
            .collect()
    }

    /// Four conversation turns (900 of 1,200 input tokens cached) and one
    /// compaction call (10 of 1,000 cached).
    fn mixed_totals() -> UsageTotals {
        UsageTotals {
            input_tokens: 2_200,
            output_tokens: 300,
            reasoning_tokens: 100,
            cache_read_tokens: 910,
            cache_read_reported_requests: 5,
            cache_reported_input_tokens: 2_200,
            requests: 5,
            sessions: 2,
            conversation: CacheTotals {
                requests: 4,
                cache_read_tokens: 900,
                cache_read_reported_requests: 4,
                cache_reported_input_tokens: 1_200,
            },
            ..UsageTotals::default()
        }
    }

    /// Totals whose every request is a conversation turn.
    fn conversation_only(mut totals: UsageTotals) -> UsageTotals {
        totals.conversation = totals.cache();
        totals
    }

    #[test]
    fn conversation_cache_ratio_excludes_auxiliary_calls() {
        let totals = mixed_totals();

        // Mixing in the compaction call would report 41.4%.
        assert_eq!(cache_hit_label(totals.cache()), "41.4%");
        assert_eq!(cache_hit_label(totals.conversation), "75%");
        assert_eq!(cache_hit_label(totals.auxiliary()), "1%");
        assert_eq!(uncached_per_turn_label(totals.conversation), "75");
        assert_eq!(uncached_per_turn_label(CacheTotals::default()), "—");
        assert_eq!(
            uncached_per_turn_label(CacheTotals {
                requests: 1,
                ..CacheTotals::default()
            }),
            "Unknown"
        );
    }

    #[test]
    fn stats_overlay_renders_overview_and_models_without_clipping_core_controls() {
        let snapshot = UsageSnapshot {
            overview: UsagePeriods {
                overall: mixed_totals(),
                session: UsageTotals {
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
                        reasoning_tokens: 0,
                        ..mixed_totals()
                    },
                    ..UsagePeriods::default()
                },
            }],
            activity: Vec::new(),

            session_activity: Vec::new(),
        };
        let mut stats = StatsOverlay::loaded(snapshot);
        let area = Rect::new(0, 0, 80, 24);
        let mut buffer = Buffer::empty(area);
        render(&stats, area, &mut buffer);
        let overview = buffer_text(&buffer);
        assert!(overview.contains("Usage statistics"));
        assert!(overview.contains("Token breakdown"));

        assert!(overview.contains("Cache write"));
        assert!(overview.contains("Input (uncached)"));
        assert!(overview.contains("75%"));
        assert!(overview.contains("Uncached / turn"));
        assert!(overview.contains("Aux cache hit"));
        assert!(overview.contains("1%"));
        assert!(!overview.contains("41.4%"));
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
        assert!(buffer_text(&buffer).contains("2.5k tokens · 75% hit · 5 req"));

        stats.select_period(StatsPeriod::Session);
        let mut buffer = Buffer::empty(area);
        render(&stats, area, &mut buffer);
        assert!(buffer_text(&buffer).contains("No model requests recorded for Session."));
    }

    #[test]
    fn uncached_input_excludes_reads_and_writes_without_changing_ratio() {
        let totals = UsageTotals {
            input_tokens: 1000,
            cache_read_tokens: 700,
            cache_write_tokens: 100,
            requests: 1,
            cache_read_reported_requests: 1,
            cache_reported_input_tokens: 1000,
            ..UsageTotals::default()
        };
        assert_eq!(uncached_input_label(&totals), "200");
        assert_eq!(cache_hit_label(totals.cache()), "70%");
        assert_eq!(cache_hit_label(CacheTotals::default()), "—");
    }

    #[test]
    fn overview_heatmap_keeps_coverage_and_navigation_visible() {
        let today = chrono::NaiveDate::from_ymd_opt(2026, 9, 21).unwrap();
        let snapshot = UsageSnapshot {
            overview: UsagePeriods {
                overall: conversation_only(UsageTotals {
                    input_tokens: 2_000,
                    cache_reported_input_tokens: 1_000,
                    cache_read_tokens: 780,
                    cache_read_reported_requests: 8,
                    requests: 10,
                    ..UsageTotals::default()
                }),
                ..UsagePeriods::default()
            },
            activity: (0..365)
                .map(|offset| mimir_memory::DailyUsage {
                    date: today - chrono::Duration::days(364 - offset),
                    tokens: if offset % 3 == 0 { 100 } else { 0 },
                    requests: 1,
                })
                .collect(),
            ..UsageSnapshot::default()
        };
        for width in [40, 80, 120] {
            let area = Rect::new(0, 0, width, 30);
            let mut buffer = Buffer::empty(area);
            render(&StatsOverlay::loaded(snapshot.clone()), area, &mut buffer);
            let text = buffer_text(&buffer);
            for expected in ["78%*", "8/10", "Less", "More", "█", "·", "esc"] {
                assert!(
                    text.contains(expected),
                    "missing {expected} at width {width}"
                );
            }
            assert!(!text.contains('■'));
        }
    }

    #[test]
    fn partial_cache_percentage_excludes_unreported_input() {
        let totals = UsageTotals {
            input_tokens: 10_000,
            cache_read_tokens: 700,
            cache_reported_input_tokens: 1_000,
            cache_read_reported_requests: 1,
            requests: 2,
            ..UsageTotals::default()
        };
        assert_eq!(cache_hit_label(totals.cache()), "70%*");
        assert_eq!(cache_read_label(&totals), "700*");
        assert!(
            cache_coverage_note(&totals, 90)
                .to_string()
                .contains("1/2 requests reported")
        );
        assert!(
            cache_coverage_note(&totals, 38)
                .to_string()
                .contains("reported-input %")
        );
    }

    #[test]
    fn stats_renders_unknown_partial_and_explicit_zero_in_every_layout() {
        for (reported, expected) in [(0, "Unknown"), (1, "0%*"), (2, "0%")] {
            let totals = conversation_only(UsageTotals {
                input_tokens: 100,
                requests: 2,
                cache_read_reported_requests: reported,
                cache_reported_input_tokens: reported * 50,
                ..UsageTotals::default()
            });
            let snapshot = UsageSnapshot {
                overview: UsagePeriods {
                    overall: totals.clone(),
                    ..UsagePeriods::default()
                },
                models: vec![ModelUsage {
                    provider: "ollama".into(),
                    model: "test".into(),
                    periods: UsagePeriods {
                        overall: totals,
                        ..UsagePeriods::default()
                    },
                }],
                ..UsageSnapshot::default()
            };
            for width in [40, 80, 120] {
                let mut stats = StatsOverlay::loaded(snapshot.clone());
                for _ in 0..2 {
                    let area = Rect::new(0, 0, width, 30);
                    let mut buffer = Buffer::empty(area);
                    render(&stats, area, &mut buffer);
                    assert!(
                        buffer_text(&buffer).contains(expected),
                        "{width}: {expected}"
                    );
                    stats.select_next_tab();
                }
            }
        }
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
        let narrow = navigation_line(&stats, 30).to_string();
        assert!(
            narrow.contains("Overview")
                && narrow.contains('›')
                && narrow.ends_with(" A   D   W   M "),
            "{narrow}"
        );
        for width in [12, 24, 42, 92] {
            let footer = footer_line(width);
            assert!(line_width(&footer) <= usize::from(width));
        }

        let navigation = navigation_line(&stats, 92);
        assert_eq!(navigation.spans[0].style.bg, Some(highlight_bg()));
        let metric = metric_text_row("Sessions", "42".to_string(), 20);
        assert_eq!(metric.spans[0].style.fg, Some(muted_color()));
        assert_eq!(metric.spans[2].style.fg, Some(text_color()));

        let model = model_columns("供应商/模型🚀", "123", "100", "20", "95%", "3", 64);
        assert_eq!(usize::from(model.cell_width()), 64);
    }
}
