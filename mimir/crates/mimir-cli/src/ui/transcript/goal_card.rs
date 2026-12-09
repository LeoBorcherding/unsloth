//! A completed goal as a card: the reviewed checklist with its evidence, in
//! the same tinted surface as the plan card.
use mimir_types::GoalRecord;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};

use super::card;
use crate::ui::hyperlink::LinkedLine;
use crate::ui::text::wrap::WrapOptions;
use crate::ui::{markdown, terminal_text, theme};

const CHECK: &str = "✓ ";

pub(super) fn goal_card_lines(goal: &GoalRecord, width: u16) -> Vec<LinkedLine> {
    let width = usize::from(width);
    let inner = card::inner_width(width);
    let Some(completion) = &goal.completion else {
        return Vec::new();
    };
    let mut rows = vec![card::header(
        Span::styled(
            "Goal complete",
            Style::default()
                .fg(theme::success_color())
                .add_modifier(Modifier::BOLD),
        ),
        markdown::render_inline(
            &terminal_text(&goal.objective),
            theme::body_style().add_modifier(Modifier::BOLD),
        ),
        &summary(goal, &completion.completed_at),
        inner,
    )];
    rows.push(LinkedLine::default());
    let indent = " ".repeat(CHECK.chars().count());
    for entry in &completion.checklist {
        let mut requirement = Line::from(Span::styled(
            CHECK,
            Style::default().fg(theme::success_color()),
        ));
        requirement.spans.extend(
            markdown::render_inline(
                &terminal_text(&entry.requirement),
                theme::body_style().add_modifier(Modifier::BOLD),
            )
            .spans,
        );
        rows.extend(
            LinkedLine::from(requirement)
                .wrap(&WrapOptions::new(inner.max(1)).subsequent_indent(indent.clone())),
        );
        let evidence =
            markdown::render_inline(&terminal_text(&entry.evidence), theme::muted_style());
        rows.extend(
            LinkedLine::from(evidence).wrap(
                &WrapOptions::new(inner.max(1))
                    .initial_indent(indent.clone())
                    .subsequent_indent(indent.clone()),
            ),
        );
    }
    if let Some(limitations) = &completion.limitations {
        rows.push(LinkedLine::default());
        let mut line = Line::from(Span::styled("Limitations  ", theme::system_marker_style()));
        line.spans.extend(
            markdown::render_inline(&terminal_text(limitations), theme::body_style()).spans,
        );
        rows.extend(LinkedLine::from(line).wrap(&WrapOptions::new(inner.max(1))));
    }
    card::paint(rows, width)
}

/// Elapsed time and work turns, e.g. `12m · 3 turns`.
fn summary(goal: &GoalRecord, completed_at: &str) -> String {
    let turns = match goal.work_rounds_started {
        1 => "1 turn".to_string(),
        turns => format!("{turns} turns"),
    };
    crate::goal::elapsed_seconds(&goal.started_at, completed_at).map_or(turns.clone(), |seconds| {
        format!(
            "{} · {turns}",
            crate::duration::format_duration(std::time::Duration::from_secs(seconds))
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ui::transcript::card::{RAIL, band_bg};
    use mimir_types::{GoalCompletion, GoalRequirement};

    fn goal() -> GoalRecord {
        GoalRecord {
            id: mimir_types::GoalId::new("goal"),
            revision: 4,
            objective: "Add CSV export".into(),
            phase: mimir_types::GoalPhase::Complete,
            cause: mimir_types::GoalCause::ReviewAccepted,
            reason: None,
            review_gap: None,
            work_rounds_started: 3,
            completion: Some(GoalCompletion {
                checklist: vec![
                    GoalRequirement {
                        requirement: "`mimir export` writes CSV".into(),
                        evidence: "cargo run -- export --format csv wrote out.csv".into(),
                    },
                    GoalRequirement {
                        requirement: "JSON export unchanged".into(),
                        evidence: "cargo test export:: passed (14 tests)".into(),
                    },
                ],
                limitations: Some("Excel dialect is not supported.".into()),
                completed_at: "2026-09-28T10:12:30Z".into(),
            }),
            done_when: Vec::new(),
            max_rounds: None,
            started_at: "2026-09-28T10:00:00Z".into(),
            alternative: None,
            accepted_alternatives: Vec::new(),
        }
    }

    #[test]
    fn card_shows_the_checklist_with_evidence_and_the_run_summary() {
        let lines = goal_card_lines(&goal(), 90);
        let rows = lines.iter().map(LinkedLine::text).collect::<Vec<_>>();
        assert!(
            rows.iter().all(|row| row.chars().count() == 90),
            "{rows:#?}"
        );
        assert!(rows.iter().all(|row| row.starts_with(RAIL)));
        assert!(rows[1].contains("Goal complete  Add CSV export"));
        assert!(
            rows[1].trim_end().ends_with("12m 30s · 3 turns"),
            "{}",
            rows[1]
        );
        let body = rows.join("\n");
        assert!(body.contains("✓ mimir export writes CSV"), "{body}");
        assert!(body.contains("    cargo run -- export --format csv wrote out.csv"));
        assert!(body.contains("✓ JSON export unchanged"));
        assert!(body.contains("Limitations  Excel dialect is not supported."));
        // Every cell is painted; inline code keeps its own code background.
        assert!(
            lines
                .iter()
                .flat_map(|line| &line.line.spans)
                .all(|span| span.style.bg.is_some())
        );
        assert!(
            lines
                .iter()
                .all(|line| line.line.spans[0].style.bg == Some(band_bg()))
        );
    }

    #[test]
    fn narrow_widths_stay_within_bounds() {
        let mut hostile = goal();
        hostile.objective = "Ship \u{1b}[31mred 界面".into();
        for width in [0, 1, 8, 20, 24, 40, 120] {
            for line in goal_card_lines(&hostile, width) {
                assert!(line.line.width() <= usize::from(width).max(1), "{width}");
                assert!(!line.text().contains('\u{1b}'));
            }
        }
    }
}
