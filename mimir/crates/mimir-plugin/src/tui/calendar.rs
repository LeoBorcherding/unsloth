//! Shared bounded calendar layout for native and guest usage views.
use super::{ActivityDay, Emphasis, SceneSpan, Tone};
use chrono::{Datelike, Duration, NaiveDate};
use std::collections::BTreeMap;

fn text(value: impl Into<String>) -> SceneSpan {
    SceneSpan {
        style: None,
        text: value.into(),
        tone: Tone::Muted,
        emphasis: Emphasis::Plain,
    }
}
fn cell(level: u8) -> SceneSpan {
    SceneSpan {
        style: None,
        text: match level {
            0 => "· ",
            1 => "░ ",
            2 => "▒ ",
            3 => "▓ ",
            _ => "█ ",
        }
        .into(),
        tone: if level == 0 {
            Tone::Muted
        } else {
            Tone::Accent
        },
        emphasis: if level <= 1 {
            Emphasis::Dim
        } else {
            Emphasis::Plain
        },
    }
}

/// Fixed cells, Monday-first weeks, month labels and an intensity legend.
/// Missing days inside the range are zero; dates outside it are blank.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "calendar input is capped at 366 days and rendered output at 53 weeks, so every conversion is bounded"
)]
pub fn activity_calendar_lines(days: &[ActivityDay], width: u16) -> Vec<Vec<SceneSpan>> {
    let values: BTreeMap<_, _> = days
        .iter()
        .take(366)
        .filter_map(|day| {
            NaiveDate::parse_from_str(&day.date, "%Y-%m-%d")
                .ok()
                .map(|date| (date, day.value))
        })
        .collect();
    let Some((&first, &last)) = values
        .first_key_value()
        .zip(values.last_key_value())
        .map(|((a, _), (b, _))| (a, b))
    else {
        return vec![];
    };
    let available = usize::from(width.saturating_sub(3) / 2);
    if available < 4 {
        return vec![];
    }
    let Some(end) = last.checked_add_signed(Duration::days(i64::from(
        6 - last.weekday().num_days_from_monday(),
    ))) else {
        return vec![];
    };
    let total = ((end - first).num_days() as usize + 7) / 7;
    let weeks = available.min(total).min(53);
    let Some(start) = end.checked_sub_signed(Duration::days((weeks * 7 - 1) as i64)) else {
        return vec![];
    };
    let peak = values.values().copied().max().unwrap_or(0);
    let mut header = vec![' '; 3 + weeks * 2];
    let mut next = 3;
    for offset in 0..weeks * 7 {
        let date = start + Duration::days(offset as i64);
        if date.day() != 1 {
            continue;
        }
        let col = 3 + offset / 7 * 2;
        if col < next || col + 3 > header.len() {
            continue;
        }
        for (i, c) in date.format("%b").to_string().chars().enumerate() {
            header[col + i] = c;
        }
        next = col + 4;
    }
    let mut rows = vec![vec![text(header.into_iter().collect::<String>())]];
    for (weekday, label) in ["Mo ", "   ", "We ", "   ", "Fr ", "   ", "Su "]
        .iter()
        .enumerate()
    {
        let mut row = vec![text(*label)];
        for week in 0..weeks {
            let date = start + Duration::days((week * 7 + weekday) as i64);
            if date < first || date > last {
                row.push(text("  "));
                continue;
            }
            let value = values.get(&date).copied().unwrap_or(0);
            let level = if value == 0 || peak == 0 {
                0
            } else {
                (((u128::from(value) * 4 - 1) / u128::from(peak)) + 1) as u8
            };
            row.push(cell(level));
        }
        rows.push(row);
    }
    let mut legend = vec![text("Less ")];
    legend.extend((0..=4).map(cell));
    legend.push(text("More"));
    if width >= 19 {
        rows.push(legend);
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sparse_calendar_has_bounded_rows_labels_and_shared_legend() {
        let days = vec![
            ActivityDay {
                date: "2026-01-01".into(),
                value: 1,
            },
            ActivityDay {
                date: "2026-03-01".into(),
                value: 100,
            },
        ];
        for width in [19, 40, 80, 120] {
            let rows = activity_calendar_lines(&days, width);
            assert_eq!(rows.len(), 9);
            assert!(
                rows.iter()
                    .all(|r| r.iter().map(|s| s.text.chars().count()).sum::<usize>()
                        <= usize::from(width))
            );
            assert_eq!(rows[1][0].text, "Mo ");
            assert_eq!(rows[7][0].text, "Su ");
            assert_eq!(rows[8][0].text, "Less ");
            assert_eq!(rows[8].len(), 7);
        }
        assert!(activity_calendar_lines(&days, 10).is_empty());
    }
}
