use std::{fmt::Write as _, time::Duration};

use cersei_tools::status_update::{StatusItem, StatusItemStatus};
use ratatui::{
    buffer::{Buffer, CellWidth},
    layout::Rect,
    style::{Modifier, Style},
    text::{Line, Span},
    widgets::{Paragraph, Widget},
};

use crate::state::{ActiveTaskMetrics, StatusState};

use super::{
    status::compact_tokens,
    text::width::truncate_to_width,
    theme::{
        accent_color, app_bg, muted_color, shell_output_style, subtle_color, success_color,
        text_color, warning_color,
    },
};

pub(super) fn status_band_height(state: &StatusState) -> u16 {
    let active_rows = state
        .items()
        .iter()
        .filter(|item| item.status == StatusItemStatus::InProgress)
        .count();
    let active_height = u16::try_from(active_rows.saturating_add(1)).unwrap_or(u16::MAX);
    state.visible_height(MAX_STATUS_HEIGHT.max(active_height))
}

pub(super) const MAX_STATUS_HEIGHT: u16 = 6;
const SPINNER_FRAME_DURATION: Duration = Duration::from_millis(500);

pub(super) fn render_status_band(
    state: &StatusState,
    metrics: Option<&ActiveTaskMetrics>,
    area: Rect,
    buf: &mut Buffer,
) {
    if state.is_empty() || area.height == 0 {
        return;
    }

    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));
    Paragraph::new(truncate_line(
        task_header_line(state),
        usize::from(area.width),
    ))
    .render(Rect::new(area.x, area.y, area.width, 1), buf);

    let row_capacity = usize::from(area.height.saturating_sub(1));
    for (row_index, row) in visible_rows(state.items(), row_capacity).iter().enumerate() {
        let y = area
            .y
            .saturating_add(1)
            .saturating_add(u16::try_from(row_index).unwrap_or(u16::MAX));
        if y >= area.bottom() {
            break;
        }
        render_row(row, metrics, Rect::new(area.x, y, area.width, 1), buf);
    }
}

pub(super) fn render_compact_status(
    state: &StatusState,
    metrics: Option<&ActiveTaskMetrics>,
    area: Rect,
    buf: &mut Buffer,
) {
    if state.is_empty() || area.height == 0 {
        return;
    }

    buf.set_style(area, Style::default().fg(text_color()).bg(app_bg()));
    let line = compact_status_line(state, metrics, usize::from(area.width));
    Paragraph::new(line).render(Rect::new(area.x, area.y, area.width, 1), buf);
}

fn compact_status_line(
    state: &StatusState,
    metrics: Option<&ActiveTaskMetrics>,
    width: usize,
) -> Line<'static> {
    let header = task_header_line(state).spans;
    let Some((index, item)) = state
        .items()
        .iter()
        .enumerate()
        .find(|(_, item)| item.status == StatusItemStatus::InProgress)
        .map(|(index, item)| (index.saturating_add(1), item))
    else {
        return truncate_line(Line::from(header), width);
    };

    let separator = Span::styled(" · ", Style::default().fg(muted_color()).bg(app_bg()));
    let mut candidates = vec![task_spans(item, index, metrics, false, true, true)];
    if matching_metrics(item, index, metrics).is_some() {
        candidates.push(task_spans(item, index, metrics, false, false, true));
    }
    if !item.blocked_by.is_empty() {
        candidates.push(task_spans(item, index, metrics, false, false, false));
    }

    let header_width = spans_width(&header);
    let separator_width = usize::from(separator.content.as_ref().cell_width());
    for task in &candidates {
        if header_width
            .saturating_add(separator_width)
            .saturating_add(spans_width(task))
            <= width
        {
            let mut spans = header.clone();
            spans.push(separator.clone());
            spans.extend(task.clone());
            return Line::from(spans);
        }
    }

    if header_width.saturating_add(separator_width) >= width {
        return truncate_line(Line::from(header), width);
    }

    let mut spans = header;
    spans.push(separator);
    let task_width = width.saturating_sub(header_width.saturating_add(separator_width));
    let task = candidates.pop().unwrap_or_default();
    spans.extend(truncate_line(Line::from(task), task_width).spans);
    Line::from(spans)
}

fn task_header_line(state: &StatusState) -> Line<'static> {
    let total = state.total_count();
    let count = |target| {
        state
            .items()
            .iter()
            .filter(|item| item.status == target)
            .count()
    };
    let done = count(StatusItemStatus::Completed);
    let in_progress = count(StatusItemStatus::InProgress);
    let open = count(StatusItemStatus::Pending);
    let failed = count(StatusItemStatus::Failed);
    let cancelled = count(StatusItemStatus::Cancelled);
    let noun = if total == 1 { "task" } else { "tasks" };
    let mut summary =
        format!("{total} {noun} ({done} done, {in_progress} in progress, {open} open");
    if failed > 0 {
        let _ = write!(summary, ", {failed} failed");
    }
    if cancelled > 0 {
        let _ = write!(summary, ", {cancelled} cancelled");
    }
    summary.push(')');
    Line::from(Span::styled(
        summary,
        Style::default().fg(accent_color()).bg(app_bg()),
    ))
}

fn render_row(
    row: &StatusRow<'_>,
    metrics: Option<&ActiveTaskMetrics>,
    area: Rect,
    buf: &mut Buffer,
) {
    let line = match row {
        StatusRow::Item(index, status) => truncate_line(
            Line::from(task_spans(status, *index, metrics, false, true, true)),
            usize::from(area.width),
        ),
        StatusRow::Earlier(hidden) => overflow_line(*hidden, "earlier", usize::from(area.width)),
        StatusRow::More(hidden) => overflow_line(*hidden, "more", usize::from(area.width)),
    };
    Paragraph::new(line).render(area, buf);
}

fn overflow_line(hidden: usize, direction: &str, width: usize) -> Line<'static> {
    truncate_line(
        Line::from(Span::styled(
            format!("… {hidden} {direction}"),
            Style::default().fg(subtle_color()).bg(app_bg()),
        )),
        width,
    )
}

fn task_spans(
    item: &StatusItem,
    index: usize,
    metrics: Option<&ActiveTaskMetrics>,
    indent: bool,
    include_metrics: bool,
    include_blockers: bool,
) -> Vec<Span<'static>> {
    let active = matching_metrics(item, index, metrics);
    let (glyph, icon_style, label_style) = match item.status {
        StatusItemStatus::Completed => (
            "✓",
            Style::default().fg(success_color()).bg(app_bg()),
            Style::default()
                .fg(muted_color())
                .bg(app_bg())
                .add_modifier(Modifier::DIM | Modifier::CROSSED_OUT),
        ),
        StatusItemStatus::InProgress if active.is_some() => {
            let elapsed = active.map_or(Duration::ZERO, |metrics| metrics.elapsed);
            (
                "∗",
                Style::default().fg(spinner_color(elapsed)).bg(app_bg()),
                Style::default().fg(accent_color()).bg(app_bg()),
            )
        }
        StatusItemStatus::InProgress => (
            "▪",
            Style::default().fg(accent_color()).bg(app_bg()),
            Style::default().fg(text_color()).bg(app_bg()),
        ),
        StatusItemStatus::Pending => (
            "▫",
            Style::default().fg(subtle_color()).bg(app_bg()),
            Style::default().fg(text_color()).bg(app_bg()),
        ),
        StatusItemStatus::Failed => (
            "✖",
            Style::default().fg(warning_color()).bg(app_bg()),
            Style::default().fg(muted_color()).bg(app_bg()),
        ),
        StatusItemStatus::Cancelled => (
            "⊘",
            Style::default().fg(muted_color()).bg(app_bg()),
            Style::default()
                .fg(muted_color())
                .bg(app_bg())
                .add_modifier(Modifier::DIM),
        ),
    };
    let label = if item.status == StatusItemStatus::InProgress {
        item.active_form.as_str()
    } else {
        item.step.as_str()
    };
    let mut spans = Vec::new();
    if indent {
        spans.push(Span::styled("  ", Style::default().bg(app_bg())));
    }
    spans.push(Span::styled(glyph, icon_style));
    spans.push(Span::styled(" ", Style::default().bg(app_bg())));
    spans.push(Span::styled(format!("#{index} {label}"), label_style));

    if include_metrics && let Some(metrics) = active {
        let quiet = shell_output_style().bg(app_bg());
        spans.push(Span::styled(
            format!(" ({} · ", format_duration(metrics.elapsed)),
            quiet,
        ));
        spans.push(Span::styled("↑", quiet));
        spans.push(Span::styled(
            format!(" {} ", compact_tokens(metrics.input_tokens)),
            quiet,
        ));
        spans.push(Span::styled("↓", quiet));
        spans.push(Span::styled(
            format!(" {})", compact_tokens(metrics.output_tokens)),
            quiet,
        ));
    }
    if include_blockers && !item.blocked_by.is_empty() {
        let blockers = item
            .blocked_by
            .iter()
            .map(|blocked| format!("#{blocked}"))
            .collect::<Vec<_>>()
            .join(", ");
        spans.push(Span::styled(
            format!(" › blocked by {blockers}"),
            shell_output_style().bg(app_bg()),
        ));
    }
    spans
}

fn matching_metrics<'a>(
    item: &StatusItem,
    index: usize,
    metrics: Option<&'a ActiveTaskMetrics>,
) -> Option<&'a ActiveTaskMetrics> {
    metrics.filter(|metrics| metrics.task_index == index && metrics.step == item.step)
}

fn spinner_color(elapsed: Duration) -> ratatui::style::Color {
    if (elapsed.as_millis() / SPINNER_FRAME_DURATION.as_millis()).is_multiple_of(2) {
        accent_color()
    } else {
        subtle_color()
    }
}

fn format_duration(duration: Duration) -> String {
    let total_seconds = duration.as_secs();
    let seconds = total_seconds % 60;
    let total_minutes = total_seconds / 60;
    if total_minutes == 0 {
        return format!("{seconds}s");
    }
    let minutes = total_minutes % 60;
    let hours = total_minutes / 60;
    if hours == 0 {
        return format!("{minutes}m {seconds:02}s");
    }
    format!("{hours}h {minutes:02}m {seconds:02}s")
}

fn truncate_line(line: Line<'static>, width: usize) -> Line<'static> {
    let full_width = spans_width(&line.spans);
    if full_width <= width {
        return line;
    }
    if width == 0 {
        return Line::default();
    }
    if width <= 3 {
        return Line::from(Span::styled(
            ".".repeat(width),
            Style::default().fg(subtle_color()).bg(app_bg()),
        ));
    }

    let content_width = width - 3;
    let mut remaining = content_width;
    let mut output = Vec::new();
    let mut ellipsis_style = Style::default().fg(subtle_color()).bg(app_bg());
    for span in line.spans {
        if remaining == 0 {
            break;
        }
        let span_width = usize::from(span.content.as_ref().cell_width());
        if span_width <= remaining {
            remaining -= span_width;
            ellipsis_style = span.style;
            output.push(span);
        } else {
            let content = truncate_to_width(span.content.as_ref(), remaining);
            ellipsis_style = span.style;
            if !content.is_empty() {
                output.push(Span::styled(content, span.style));
            }
            break;
        }
    }
    output.push(Span::styled("...", ellipsis_style));
    Line::from(output)
}

fn spans_width(spans: &[Span<'_>]) -> usize {
    spans
        .iter()
        .map(|span| usize::from(span.content.as_ref().cell_width()))
        .sum()
}

#[derive(Debug, Clone, Copy)]
enum StatusRow<'a> {
    Item(usize, &'a StatusItem),
    Earlier(usize),
    More(usize),
}

fn visible_rows(items: &[StatusItem], row_capacity: usize) -> Vec<StatusRow<'_>> {
    if row_capacity == 0 {
        return Vec::new();
    }
    if items.len() <= row_capacity {
        return items
            .iter()
            .enumerate()
            .map(|(index, item)| StatusRow::Item(index.saturating_add(1), item))
            .collect();
    }

    let mut active_indices = items
        .iter()
        .enumerate()
        .filter_map(|(index, item)| (item.status == StatusItemStatus::InProgress).then_some(index))
        .collect::<Vec<_>>();
    if active_indices.len() > 1 {
        let mut candidates = (0..items.len())
            .filter(|index| !active_indices.contains(index))
            .map(|index| {
                let distance = active_indices
                    .iter()
                    .map(|active| active.abs_diff(index))
                    .min()
                    .unwrap_or(usize::MAX);
                (distance, index)
            })
            .collect::<Vec<_>>();
        candidates.sort_unstable();
        active_indices.extend(
            candidates
                .into_iter()
                .map(|(_, index)| index)
                .take(row_capacity.saturating_sub(active_indices.len())),
        );
        active_indices.sort_unstable();
        active_indices.truncate(row_capacity);
        return active_indices
            .into_iter()
            .map(|index| StatusRow::Item(index.saturating_add(1), &items[index]))
            .collect();
    }

    let Some(active) = items
        .iter()
        .position(|item| item.status == StatusItemStatus::InProgress)
    else {
        if row_capacity == 1 {
            return vec![StatusRow::Item(1, &items[0])];
        }
        let visible = row_capacity.saturating_sub(1).min(items.len());
        let mut rows = items[..visible]
            .iter()
            .enumerate()
            .map(|(index, item)| StatusRow::Item(index.saturating_add(1), item))
            .collect::<Vec<_>>();
        rows.push(StatusRow::More(items.len().saturating_sub(visible)));
        return rows;
    };
    if row_capacity == 1 {
        return vec![StatusRow::Item(active.saturating_add(1), &items[active])];
    }
    if row_capacity == 2 {
        return if active == 0 {
            vec![
                StatusRow::Item(1, &items[active]),
                StatusRow::More(items.len().saturating_sub(1)),
            ]
        } else {
            vec![
                StatusRow::Earlier(active),
                StatusRow::Item(active.saturating_add(1), &items[active]),
            ]
        };
    }

    let (start, end) = active_window(items.len(), active, row_capacity);
    let mut rows = Vec::with_capacity(row_capacity);
    if start > 0 {
        rows.push(StatusRow::Earlier(start));
    }
    rows.extend(
        items[start..end]
            .iter()
            .enumerate()
            .map(|(offset, item)| StatusRow::Item(start + offset + 1, item)),
    );
    if end < items.len() {
        rows.push(StatusRow::More(items.len().saturating_sub(end)));
    }
    rows
}

fn active_window(len: usize, active: usize, row_capacity: usize) -> (usize, usize) {
    let initial_markers = usize::from(active > 0) + usize::from(active.saturating_add(1) < len);
    let initial_visible = row_capacity.saturating_sub(initial_markers).max(1).min(len);
    let (start, end) = centered_window(len, active, initial_visible);
    let actual_markers = usize::from(start > 0) + usize::from(end < len);
    if actual_markers == initial_markers {
        return (start, end);
    }

    let visible = row_capacity.saturating_sub(actual_markers).max(1).min(len);
    centered_window(len, active, visible)
}

fn centered_window(len: usize, active: usize, visible: usize) -> (usize, usize) {
    let start = active
        .saturating_sub(visible / 2)
        .min(len.saturating_sub(visible));
    (start, start.saturating_add(visible))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn status(step: &str, active_form: &str, status: StatusItemStatus) -> StatusItem {
        StatusItem {
            step: step.to_string(),
            active_form: active_form.to_string(),
            status,
            blocked_by: vec![],
        }
    }

    fn metrics(index: usize, step: &str, elapsed: Duration) -> ActiveTaskMetrics {
        ActiveTaskMetrics {
            task_index: index,
            step: step.to_string(),
            elapsed,
            input_tokens: 4_100,
            output_tokens: 1_200,
        }
    }

    fn rendered_rows(
        state: &StatusState,
        metrics: Option<&ActiveTaskMetrics>,
        width: u16,
        height: u16,
    ) -> Vec<String> {
        let area = Rect::new(0, 0, width, height);
        let mut buffer = Buffer::empty(area);
        render_status_band(state, metrics, area, &mut buffer);
        (area.top()..area.bottom())
            .map(|row| {
                (area.left()..area.right())
                    .map(|column| buffer[(column, row)].symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect()
    }

    fn line_text(line: &Line<'_>) -> String {
        line.spans
            .iter()
            .map(|span| span.content.as_ref())
            .collect()
    }

    #[test]
    fn header_uses_exact_counts_pluralization_and_named_terminal_outcomes() {
        let state = StatusState::from_items(vec![
            status("Done", "Doing", StatusItemStatus::Completed),
            status("Active", "Acting", StatusItemStatus::InProgress),
            status("Open one", "Opening one", StatusItemStatus::Pending),
            status("Open two", "Opening two", StatusItemStatus::Pending),
            status("Broken", "Breaking", StatusItemStatus::Failed),
            status("Stopped", "Stopping", StatusItemStatus::Cancelled),
        ]);
        assert_eq!(
            rendered_rows(&state, None, 100, 1)[0],
            "6 tasks (1 done, 1 in progress, 2 open, 1 failed, 1 cancelled)"
        );

        let one = StatusState::from_items(vec![status(
            "Only",
            "Working",
            StatusItemStatus::InProgress,
        )]);
        assert_eq!(
            rendered_rows(&one, None, 80, 1)[0],
            "1 task (0 done, 1 in progress, 0 open)"
        );

        assert!(
            task_header_line(&state)
                .spans
                .iter()
                .all(|span| span.style.fg == Some(accent_color()))
        );
    }

    #[test]
    fn rows_use_source_numbers_exact_glyphs_and_blockers() {
        let mut pending = status(
            "Summarize findings",
            "Summarizing",
            StatusItemStatus::Pending,
        );
        pending.blocked_by = vec![1, 2];
        let state = StatusState::from_items(vec![
            status(
                "Design the flux capacitor",
                "Designing",
                StatusItemStatus::Completed,
            ),
            status(
                "Acquire plutonium",
                "Acquiring plutonium…",
                StatusItemStatus::InProgress,
            ),
            pending,
            status("Failed validation", "Validating", StatusItemStatus::Failed),
            status("Cancelled launch", "Launching", StatusItemStatus::Cancelled),
        ]);
        assert_eq!(
            rendered_rows(&state, None, 100, 6),
            vec![
                "5 tasks (1 done, 1 in progress, 1 open, 1 failed, 1 cancelled)",
                "✓ #1 Design the flux capacitor",
                "▪ #2 Acquiring plutonium…",
                "▫ #3 Summarize findings › blocked by #1, #2",
                "✖ #4 Failed validation",
                "⊘ #5 Cancelled launch",
            ]
        );

        let pending_spans = task_spans(&state.items()[2], 3, None, true, true, true);
        let pending_label = pending_spans
            .iter()
            .find(|span| span.content.starts_with("#3"))
            .expect("pending label");
        let blocker = pending_spans
            .iter()
            .find(|span| span.content.starts_with(" ›"))
            .expect("blocker suffix");
        assert_eq!(pending_label.style.fg, Some(text_color()));
        assert_eq!(blocker.style.fg, shell_output_style().fg);
    }

    #[test]
    fn completed_label_is_muted_dim_and_crossed_out() {
        let state = StatusState::from_items(vec![status(
            "Design",
            "Designing",
            StatusItemStatus::Completed,
        )]);
        let area = Rect::new(0, 0, 40, 2);
        let mut buffer = Buffer::empty(area);
        render_status_band(&state, None, area, &mut buffer);

        assert_eq!(buffer[(0, 1)].fg, success_color());
        for x in 2..11 {
            let cell = &buffer[(x, 1)];
            assert_eq!(cell.fg, muted_color());
            assert!(cell.modifier.contains(Modifier::DIM));
            assert!(cell.modifier.contains(Modifier::CROSSED_OUT));
        }
    }

    #[test]
    fn matching_metrics_use_active_form_spinner_and_task_local_values() {
        let item = status(
            "Acquire plutonium",
            "Acquiring plutonium…",
            StatusItemStatus::InProgress,
        );
        let first = metrics(2, "Acquire plutonium", Duration::from_secs(169));
        let second = metrics(2, "Acquire plutonium", Duration::from_millis(169_500));

        assert_eq!(
            line_text(&Line::from(task_spans(
                &item,
                2,
                Some(&first),
                true,
                true,
                true,
            ))),
            "  ∗ #2 Acquiring plutonium… (2m 49s · ↑ 4.1k ↓ 1.2k)"
        );
        assert_eq!(
            line_text(&Line::from(task_spans(
                &item,
                2,
                Some(&second),
                true,
                true,
                true,
            ))),
            "  ∗ #2 Acquiring plutonium… (2m 49s · ↑ 4.1k ↓ 1.2k)"
        );
        assert_eq!(spinner_color(Duration::from_millis(499)), accent_color());
        assert_eq!(spinner_color(Duration::from_millis(500)), subtle_color());

        let mut styled_item = item.clone();
        styled_item.blocked_by = vec![1];
        let spans = task_spans(&styled_item, 2, Some(&first), true, true, true);
        let label_index = spans
            .iter()
            .position(|span| span.content.starts_with("#2"))
            .expect("active label");
        assert_eq!(spans[label_index].style.fg, Some(accent_color()));
        assert!(
            spans[label_index + 1..]
                .iter()
                .all(|span| span.style.fg == shell_output_style().fg)
        );
    }

    #[test]
    fn task_detail_theme_role_matrix() {
        let original_theme = crate::ui::theme::active_theme_name();
        let mut item = status(
            "Acquire plutonium",
            "Acquiring plutonium",
            StatusItemStatus::InProgress,
        );
        item.blocked_by = vec![1];
        let active = metrics(2, "Acquire plutonium", Duration::from_secs(22));

        for theme_name in [crate::ui::theme::DEFAULT_THEME_NAME, "nord"] {
            crate::ui::theme::set_active_theme(theme_name).expect("theme should load");
            let spans = task_spans(&item, 2, Some(&active), true, true, true);
            let label_index = spans
                .iter()
                .position(|span| span.content.starts_with("#2"))
                .unwrap_or_else(|| panic!("{theme_name}: active label"));
            let detail_color = shell_output_style().fg;
            assert!(
                spans[label_index + 1..]
                    .iter()
                    .all(|span| span.style.fg == detail_color),
                "{theme_name}: task details use shell-output role"
            );
            if theme_name == "nord" {
                assert_ne!(
                    detail_color,
                    Some(muted_color()),
                    "nord: shell output remains distinct from muted text"
                );
            }
        }
        crate::ui::theme::set_active_theme(&original_theme).expect("original theme should restore");
    }

    #[test]
    fn mismatched_or_absent_metrics_keep_active_form_without_fake_metrics() {
        let state = StatusState::from_items(vec![status(
            "Stable step",
            "Starting stable step",
            StatusItemStatus::InProgress,
        )]);
        let wrong = metrics(2, "Stable step", Duration::from_secs(8));
        assert_eq!(
            rendered_rows(&state, Some(&wrong), 80, 2)[1],
            "▪ #1 Starting stable step"
        );
        assert_eq!(
            rendered_rows(&state, None, 80, 2)[1],
            "▪ #1 Starting stable step"
        );
    }

    #[test]
    fn duration_format_boundary_matrix() {
        let cases = [
            ("seconds", Duration::from_secs(8), "8s"),
            ("minutes and seconds", Duration::from_secs(169), "2m 49s"),
            (
                "hours with padded remainder",
                Duration::from_secs(7_384),
                "2h 03m 04s",
            ),
        ];
        for (case, duration, expected) in cases {
            assert_eq!(format_duration(duration), expected, "{case}");
        }
    }

    #[test]
    fn status_token_format_boundary_matrix() {
        let cases = [
            ("plain upper boundary", 999, "999"),
            ("thousands truncation", 1_249, "1.2k"),
            ("millions", 1_300_000, "1.3M"),
        ];
        for (case, tokens, expected) in cases {
            assert_eq!(compact_tokens(tokens), expected, "{case}");
        }
    }

    #[test]
    fn capped_rows_remain_source_ordered_and_centered_on_active() {
        let state = StatusState::from_items(
            (0..9)
                .map(|index| {
                    status(
                        &format!("Task {index}"),
                        &format!("Doing task {index}"),
                        if index == 4 {
                            StatusItemStatus::InProgress
                        } else {
                            StatusItemStatus::Pending
                        },
                    )
                })
                .collect(),
        );
        assert_eq!(
            rendered_rows(&state, None, 80, MAX_STATUS_HEIGHT),
            vec![
                "9 tasks (0 done, 1 in progress, 8 open)",
                "… 3 earlier",
                "▫ #4 Task 3",
                "▪ #5 Doing task 4",
                "▫ #6 Task 5",
                "… 3 more",
            ]
        );
    }

    #[test]
    fn capped_rows_keep_separated_concurrent_lanes_visible() {
        let state = StatusState::from_items(
            (0..8)
                .map(|index| {
                    status(
                        &format!("Task {index}"),
                        &format!("Running lane {index}"),
                        if matches!(index, 1 | 6) {
                            StatusItemStatus::InProgress
                        } else {
                            StatusItemStatus::Pending
                        },
                    )
                })
                .collect(),
        );

        assert_eq!(
            rendered_rows(&state, None, 80, 4),
            vec![
                "8 tasks (0 done, 2 in progress, 6 open)",
                "▫ #1 Task 0",
                "▪ #2 Running lane 1",
                "▪ #7 Running lane 6",
            ]
        );
    }

    #[test]
    fn allocated_height_keeps_every_concurrent_lane_visible() {
        let state = StatusState::from_items(
            (0..8)
                .map(|index| {
                    status(
                        &format!("Task {index}"),
                        &format!("Running lane {index}"),
                        StatusItemStatus::InProgress,
                    )
                })
                .collect(),
        );

        let height = status_band_height(&state);
        assert_eq!(height, 9);
        let rows = rendered_rows(&state, None, 80, height);
        assert_eq!(rows.len(), 9);
        for index in 0..8 {
            assert!(
                rows.iter()
                    .any(|row| row.contains(&format!("Running lane {index}"))),
                "lane {index} was hidden in {rows:?}"
            );
        }
    }

    #[test]
    fn unicode_and_very_narrow_rows_truncate_by_terminal_width() {
        let state = StatusState::from_items(vec![status(
            "界界界 active task",
            "界界界 working",
            StatusItemStatus::InProgress,
        )]);
        assert_eq!(
            rendered_rows(&state, None, 12, 2),
            vec!["1 task (0...", "▪ #1 界 界 ..."]
        );
        assert_eq!(rendered_rows(&state, None, 2, 2), vec!["..", ".."][..]);
    }

    #[test]
    fn compact_prefers_header_then_drops_metrics_and_details() {
        let mut item = status(
            "Acquire plutonium",
            "Acquiring plutonium",
            StatusItemStatus::InProgress,
        );
        item.blocked_by = vec![1];
        let state = StatusState::from_items(vec![
            status(
                "Design flux capacitor",
                "Designing",
                StatusItemStatus::Completed,
            ),
            item,
        ]);
        let active = metrics(2, "Acquire plutonium", Duration::from_secs(8));

        assert_eq!(
            line_text(&compact_status_line(&state, Some(&active), 140)),
            "2 tasks (1 done, 1 in progress, 0 open) · ∗ #2 Acquiring plutonium (8s · ↑ 4.1k ↓ 1.2k) › blocked by #1"
        );
        assert_eq!(
            line_text(&compact_status_line(&state, Some(&active), 100)),
            "2 tasks (1 done, 1 in progress, 0 open) · ∗ #2 Acquiring plutonium › blocked by #1"
        );
        let narrow = line_text(&compact_status_line(&state, Some(&active), 80));
        assert!(
            narrow.starts_with("2 tasks (1 done, 1 in progress, 0 open) · ∗ #2"),
            "{narrow}"
        );
        assert!(!narrow.contains("4.1k"), "{narrow}");
    }
}
